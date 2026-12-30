package com.example.orders.service;

import com.example.orders.model.Customer;
import com.example.orders.repository.CustomerRepository;
import org.apache.commons.lang3.StringUtils;
import org.springframework.stereotype.Service;

@Service
public class CustomerService {

    private final CustomerRepository customerRepository;

    public CustomerService(CustomerRepository customerRepository) {
        this.customerRepository = customerRepository;
    }

    public Customer register(Long id, String name, String email) {
        if (StringUtils.isBlank(name)) {
            throw new IllegalArgumentException("name must not be blank");
        }
        Customer customer = new Customer(id, name.trim(), email);
        customerRepository.save(customer);
        return customer;
    }
}
